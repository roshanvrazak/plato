terraform {
  required_version = "~> 1.5"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "5.100.0"
    }
  }
}

variable "floci_endpoint" {
  type = string

  validation {
    condition     = can(regex("^http://127\\.0\\.0\\.1:[0-9]+$", var.floci_endpoint))
    error_message = "The ECR rehearsal requires a disposable Floci endpoint on loopback."
  }
}

variable "rehearse_eks" {
  type    = bool
  default = false
}

provider "aws" {
  region                      = "us-east-1"
  skip_credentials_validation = true
  skip_metadata_api_check     = true
  skip_requesting_account_id  = true

  endpoints {
    ec2 = var.floci_endpoint
    ecr = var.floci_endpoint
    eks = var.floci_endpoint
    iam = var.floci_endpoint
    sts = var.floci_endpoint
  }
}

resource "aws_ecr_repository" "plato" {
  for_each = toset(["plato-gateway", "plato-ui"])

  name                 = each.key
  image_tag_mutability = "IMMUTABLE"
  force_delete         = true
}

resource "aws_vpc" "rehearsal" {
  count      = var.rehearse_eks ? 1 : 0
  cidr_block = "10.42.0.0/16"
}

resource "aws_subnet" "rehearsal" {
  for_each = var.rehearse_eks ? { "us-east-1a" = "10.42.10.0/24", "us-east-1b" = "10.42.20.0/24" } : {}

  vpc_id            = aws_vpc.rehearsal[0].id
  availability_zone = each.key
  cidr_block        = each.value
}

resource "aws_iam_role" "eks" {
  count = var.rehearse_eks ? 1 : 0
  name  = "plato-eks-rehearsal"
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Service = "eks.amazonaws.com" }
      Action    = "sts:AssumeRole"
    }]
  })
}

resource "aws_iam_role_policy_attachment" "eks" {
  count      = var.rehearse_eks ? 1 : 0
  role       = aws_iam_role.eks[0].name
  policy_arn = "arn:aws:iam::aws:policy/AmazonEKSClusterPolicy"
}

resource "aws_eks_cluster" "plato" {
  count    = var.rehearse_eks ? 1 : 0
  name     = "plato-rehearsal"
  role_arn = aws_iam_role.eks[0].arn

  vpc_config {
    subnet_ids = [for subnet in aws_subnet.rehearsal : subnet.id]
  }

  timeouts {
    create = "5m"
    delete = "3m"
  }

  depends_on = [aws_ecr_repository.plato, aws_iam_role_policy_attachment.eks]
}

output "repository_uris" {
  value = { for name, repository in aws_ecr_repository.plato : name => repository.repository_url }
}
